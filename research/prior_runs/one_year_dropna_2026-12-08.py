import sys; sys.path.insert(0, "/workspace")
import datetime as dt, us_panic_index as p
t=dt.date.today(); p.DISPLAY_END=t.isoformat(); p.DISPLAY_START=(t-dt.timedelta(days=365)).isoformat()
raw = p.fetch_data().dropna()  # drop half-days where only VIX printed
s = p.compute_panic_index(raw).loc[p.DISPLAY_START:].dropna()
print("Last", s.index[-1].date(), round(s.iloc[-1],2), "| High", round(s.max(),2), s.idxmax().date(), "| pct", round((s<s.iloc[-1]).mean()*100,1))
print(s.tail(12).round(2).to_string())
