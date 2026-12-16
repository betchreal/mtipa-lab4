import sys
from pathlib import Path

import pandas as pd

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
OUT = Path("data")
OUT.mkdir(exist_ok=True)

registrations = pd.read_csv(RAW / "registrations.csv", keep_default_na=False, na_values=[""])
countries = pd.read_csv(RAW / "country_info_dict.csv", keep_default_na=False, na_values=[""])
sessions = pd.read_csv(RAW / "sessions.csv", usecols=["user_id", "session_start_dt", "duration"])
payments = pd.read_csv(RAW / "payments.csv", usecols=["user_id", "pay_dt", "amount_usd"])
splits = pd.read_csv(RAW / "user_split_groups.csv", usecols=["user_id", "group_id"])

users = registrations.rename(columns={"app": "platform"}).merge(
    countries.rename(columns={"country_name": "country"}), on="country_code", how="left")
session_stats = sessions.groupby("user_id").agg(
    sessions=("duration", "size"), session_minutes=("duration", lambda s: round(s.sum() / 60, 1)))
payment_stats = payments.groupby("user_id").agg(
    payments=("amount_usd", "size"), revenue=("amount_usd", "sum"))
users = (users
         .merge(session_stats, on="user_id", how="left")
         .merge(payment_stats, on="user_id", how="left")
         .merge(splits.drop_duplicates("user_id").rename(columns={"group_id": "ab_group"}), on="user_id", how="left"))
users[["sessions", "session_minutes", "payments", "revenue"]] = (
    users[["sessions", "session_minutes", "payments", "revenue"]].fillna(0))
users["sessions"] = users["sessions"].astype(int)
users["payments"] = users["payments"].astype(int)
users["revenue"] = users["revenue"].round(2)
users["ab_group"] = users["ab_group"].astype("Int64")
users = users[["user_id", "reg_dt", "gender", "age", "platform", "country_code", "country",
               "ab_group", "sessions", "session_minutes", "payments", "revenue"]]
users.to_csv(OUT / "users.csv.gz", index=False)

sessions["date"] = pd.to_datetime(sessions["session_start_dt"]).dt.normalize()
payments["date"] = pd.to_datetime(payments["pay_dt"]).dt.normalize()
registrations["date"] = pd.to_datetime(registrations["reg_dt"]).dt.normalize()
days = pd.date_range(sessions["date"].min(), sessions["date"].max(), name="date")
daily = pd.DataFrame(index=days)
daily["new_users"] = registrations.groupby("date").size()
daily["dau"] = sessions.groupby("date")["user_id"].nunique()
daily["sessions"] = sessions.groupby("date").size()
daily["revenue"] = payments.groupby("date")["amount_usd"].sum().round(2)
daily["payments"] = payments.groupby("date").size()
daily["payers"] = payments.groupby("date")["user_id"].nunique()
daily = daily.fillna(0)
daily["avg_check"] = (daily["revenue"] / daily["payments"]).round(2)
daily.astype({c: int for c in ["new_users", "dau", "sessions", "payments", "payers"]}).to_csv(OUT / "daily_kpi.csv")
print(users.shape, daily.shape)
