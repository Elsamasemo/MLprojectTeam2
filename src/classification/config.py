
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "H2.csv"
OUT_DIR = PROJECT_ROOT / "outputs" / "classification"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "classification"
SEED = 42
TARGET = "IsCanceled"
TEST_SIZE = 0.20
N_SPLITS = 5
EXPECTED_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
    "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "ReservedRoomType",
    "AssignedRoomType", "BookingChanges", "DepositType", "Agent", "Company",
    "DaysInWaitingList", "CustomerType", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "ReservationStatus", "ReservationStatusDate",
]

TEXT_COLUMNS = ["Children", "Country", "Agent", "Company"]

PLACEHOLDERS = {
    "Children": {"NA"},
    "Country": {"NULL"},
    "Agent": {"NULL"},
    "Company": {"NULL"},
}

MODE_COLUMNS = ["MarketSegment", "DistributionChannel"]
NO_AGENT = "No Agent"

DIRECT_LEAKAGE = ["ReservationStatus", "ReservationStatusDate"]

INDIRECT_LEAKAGE = [
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "Country",
]

BORDERLINE = [
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

NOT_USEFUL = ["ArrivalDateYear", "Company", "Babies"]

DROP_COLUMNS = DIRECT_LEAKAGE + INDIRECT_LEAKAGE + BORDERLINE + NOT_USEFUL

NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "HasCompany", "TotalNights", "TotalGuests",
]
CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MIN_CATEGORY_COUNT = 100

DECISION_THRESHOLD = 0.5
