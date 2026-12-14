"""Short, user-facing description of every data variant (for the GUI)."""

import variants as V  # rename if your variants file has another name

BASE = (
    "Reference data: cleaned bookings with date index, total nights and guests, "
    "company/waiting-list/parking/previous-stay flags, capped special requests "
    "and previous cancellations. Arrival day, babies and booking changes are dropped."
)

DESCRIPTIONS = {
    "base": BASE,
    "zero_rules": "Predicts ADR = 0 for zero nights, zero guests, room type P or complementary bookings; the model handles the rest.",
    "zero_two_stage": "First classifies whether ADR is zero, then predicts the price of non-zero bookings.",
    "dayofmonth_keep": "Keeps the arrival day of the month.",
    "guests_with_babies": "Counts babies (max 2) in total guests.",
    "bookingchanges_raw": "Adds the number of booking changes.",
    "bookingchanges_cap3": "Adds booking changes, capped at 3.",
    "bookingchanges_flag": "Adds a yes/no flag for any booking change.",
    "dow_added": "Adds the arrival day of the week.",
    "drop_IsRepeatedGuest": "Removes the repeated-guest flag.",
    "date_index_only": "Describes the date with the date index only (no year, month or week).",
    "date_year_month": "Describes the date with year and month (no date index or week).",
    "date_year_week": "Describes the date with year and week number (no date index or month).",
    "date_index_month": "Describes the date with date index and month (no year or week).",
    "season_added": "Adds a low / mid / high season column based on the month.",
    "agent_target_encoding": "Encodes each agent by its smoothed average ADR.",
    "agent_native_categorical": "Lets the model handle agents as a native category.",
    "country_top10": "Keeps the 10 most frequent countries; the rest become 'other'.",
    "country_top20": "Keeps the 20 most frequent countries; the rest become 'other'.",
    "country_min100": "Keeps countries with at least 100 bookings; the rest become 'other'.",
    "country_min1000": "Keeps countries with at least 1000 bookings; the rest become 'other'.",
    "country_frequency": "Replaces the country with its share of bookings.",
    "company_top5": "Adds the company for the 5 most frequent companies (others grouped).",
    "company_top10": "Adds the company for the 10 most frequent companies (others grouped).",
    "assigned_both": "Adds a flag for assigned room differing from reserved room.",
    "assigned_none": "Removes the assigned room type.",
    "assigned_mismatch_only": "Replaces the assigned room type with a room-mismatch flag.",
    "reserved_dropped": "Removes the reserved room type.",
    "nights_total_only": "Uses total nights only (no weekend/weekday split).",
    "nights_parts_only": "Uses weekend and weekday nights only (no total).",
    "nights_capped": "Caps weekend nights at 3 and weekday nights at 6.",
    "guests_total_only": "Uses total guests only (no adults/children split).",
    "guests_no_total": "Uses adults and children only (no total).",
    "guests_has_children": "Adds a yes/no flag for children.",
    "waitlist_raw": "Uses days on the waiting list instead of the flag.",
    "waitlist_both": "Uses days on the waiting list and the flag.",
    "prevnotcanceled_raw": "Uses the count of previous kept bookings instead of the flag.",
    "prevnotcanceled_both": "Uses the count of previous kept bookings and the flag.",
    "parking_raw": "Uses the number of parking spaces instead of the flag.",
    "parking_both": "Uses the number of parking spaces and the flag.",
    "prevcancel_uncapped": "Uses previous cancellations without the cap.",
    "prevcancel_flag": "Replaces previous cancellations with a yes/no flag.",
    "requests_uncapped": "Uses special requests without the cap.",
    "requests_flag": "Replaces special requests with a yes/no flag.",
    "drop_HasWaitingList": "Removes the waiting-list flag.",
    "drop_HasParking": "Removes the parking flag.",
    "drop_HasPrevBookingsNotCanceled": "Removes the previous-kept-bookings flag.",
    "drop_weak_all": "Removes the waiting-list, parking and previous-kept-bookings flags.",
    "lead_sqrt": "Replaces lead time with its square root.",
    "lead_log1p": "Replaces lead time with log(1 + lead time).",
    "lead_log1p_added": "Adds log(1 + lead time) next to lead time.",
    "target_log": "Trains on log(1 + ADR) and converts predictions back.",
    "inter_segment_month": "Adds market segment combined with arrival month.",
    "inter_segment_leadbin": "Adds market segment combined with a lead-time range.",
    "inter_room_month": "Adds reserved room combined with arrival month.",
    "inter_room_segment": "Adds reserved room combined with market segment.",
    "inter_room_guests": "Adds reserved room combined with number of guests.",
    "inter_room_nights": "Adds reserved room combined with number of nights.",
    "inter_segment_customer": "Adds market segment combined with customer type.",
    "inter_deposit_customer": "Adds deposit type combined with customer type.",
    "sanity_add_IsCanceled": "Leakage check only: adds cancellation status.",
    "sanity_add_ReservationStatus": "Leakage check only: adds reservation status.",
}


for k in (10, 20, 30, 40, 50):
    DESCRIPTIONS[f"agent_top{k}"] = f"Keeps the {k} most frequent agents; the rest become 'Other'."


def describe(variant):
    if variant in DESCRIPTIONS:
        return DESCRIPTIONS[variant]
    if variant in V.COMBOS:
        return "Combines: " + " ".join(DESCRIPTIONS[part] for part in V.COMBOS[variant])
    return "No description available."