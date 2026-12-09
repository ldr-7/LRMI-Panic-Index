import sys; sys.path.insert(0, "/workspace")
import datetime as dt, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates, matplotlib.ticker as mt
import us_panic_index as p
p.LOOKBACK_YEARS = 21
raw = p.fetch_data().dropna()
print("raw from", raw.index[0].date(), len(raw))
start = raw.index[0] + pd.Timedelta(days=200)
p.DISPLAY_START, p.DISPLAY_END = start.date().isoformat(), dt.date.today().isoformat()
s = p.compute_panic_index(raw).loc[p.DISPLAY_START:].dropna()
s.to_csv("/tmp/panic_long.csv")
last = s.iloc[-1]
print("last", round(last,2), "pct", round((s<last).mean()*100,1), "high", s.idxmax().date(), "low", s.idxmin().date())
for y,v in s.resample("YE").max().items(): print(y.year, "max", round(v,2), s[str(y.year)].idxmax().date())
# top episodes
print("Days >= today's level:", (s>=last).sum(), "of", len(s))
r = s.rolling(5).mean()
print("5d avg now", round(r.iloc[-1],2), "pct", round((r<r.iloc[-1]).mean()*100,1))

events = {"Lehman":"2008-10-15","Flash crash":"2010-05-20","US downgrade":"2011-08-08","China deval.":"2015-08-24",
          "Volmageddon":"2018-02-08","Q4 selloff":"2018-12-24","COVID":"2020-03-16","2022 bear":"2022-06-16",
          "SVB":"2023-03-13","Yen carry":"2024-08-05"}
fig, ax = plt.subplots(figsize=(16,7.5), facecolor="#000"); ax.set_facecolor("#000")
ax.plot(s.index, s.values, color="#FFF", lw=0.8)
ax.plot(r.index, r.values, color="#FFA500", lw=0.9, alpha=0.8)
ax.axhline(p.STRESS_LEVEL, color="#F00", lw=1)
for name,d in events.items():
    d=pd.Timestamp(d); 
    if d<s.index[0]: continue
    win=s.loc[d-pd.Timedelta(days=20):d+pd.Timedelta(days=20)]
    if win.empty: continue
    x=win.idxmax(); y=win.max()
    ax.annotate(name,(x,y),xytext=(0,8),textcoords="offset points",color="#FFA500",fontsize=8,ha="center",fontfamily="monospace")
ax.scatter([s.index[-1]],[last],color="#0F0",s=25,zorder=5)
ax.annotate(f"Now {last:.2f}",(s.index[-1],last),xytext=(-10,10),textcoords="offset points",color="#0F0",fontsize=9,ha="right",fontfamily="monospace")
ax.grid(True,color="#333",lw=0.5,ls=":")
ax.yaxis.tick_right(); ax.set_ylim(0,10.5); ax.yaxis.set_major_locator(mt.MultipleLocator(1))
ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.tick_params(colors="#CCC",labelsize=9,length=0)
for sp in ax.spines.values(): sp.set_color("#444")
ax.set_title("Panic Index — Full History",fontsize=14,color="#CCC",pad=20)
fig.text(0.06,0.95,f"├-{s.index[0]:%-d%b%Y}—",fontsize=9,color="#CCC",fontfamily="monospace")
fig.text(0.94,0.95,f"—{s.index[-1]:%-d%b%Y}-┤",fontsize=9,color="#CCC",fontfamily="monospace",ha="right")
fb=0.06; fig.text(0.07,fb,"— US Panic Index   — 5d avg",color="#CCC",fontsize=9,fontfamily="monospace")
for i,(h,v) in enumerate(zip(["High","Low","Avg.","Last","Pctile"],[f"{s.max():.2f}",f"{s.min():.2f}",f"{s.mean():.2f}",f"{last:.2f}",f"{(s<last).mean()*100:.0f}%"])):
    fig.text(0.42+i*0.1,fb,h,color="#CCC",fontsize=9,fontfamily="monospace",ha="center")
    fig.text(0.42+i*0.1,fb-0.028,v,color="#CCC",fontsize=9,fontfamily="monospace",ha="center")
plt.subplots_adjust(left=0.04,right=0.95,top=0.9,bottom=0.15)
fig.savefig("/opt/cursor/artifacts/us_panic_index_full_history.png",dpi=160,facecolor="#000",bbox_inches="tight")
