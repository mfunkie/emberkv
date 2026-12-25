from datetime import datetime, timedelta, timezone, date
from zoneinfo import ZoneInfo
import calendar, re
M={m:i+1 for i,m in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}
D={d:i for i,d in enumerate('SUN MON TUE WED THU FRI SAT'.split())}
def val(s,lo,hi,names):
    if s.upper() in names: return names[s.upper()]
    if not re.fullmatch(r'[0-9]+',s): raise ValueError(s)
    v=int(s)
    if not lo<=v<=hi: raise ValueError(s)
    return v
def field(f,lo,hi,names={},dow=False,dom=False):
    out=set()
    for it in f.split(','):
        if dom and it.upper()=='L': out.add('L'); continue
        b,sl,st=it.partition('/'); step=1
        if sl:
            if not re.fullmatch(r'[0-9]+',st) or int(st)==0: raise ValueError(it)
            step=int(st)
        if b=='*': r=range(lo,(6 if dow else hi)+1)
        elif '-' in b:
            x,y=b.split('-',1); x=val(x,lo,hi,names); y=val(y,lo,hi,names)
            if x>y:
                if not dow: raise ValueError(it)
                y+=7
            r=range(x,y+1)
        else:
            x=val(b,lo,hi,names); r=range(x,((6 if dow else hi) if sl else x)+1) if not(dow and x==7) else [7]
        out|={v%7 if dow else v for v in list(r)[::step]}
    return out
def next_fire(expr,after,tz):
    p=expr.split()
    if len(p)!=5: raise ValueError(expr)
    mi=sorted(field(p[0],0,59)); hr=sorted(field(p[1],0,23)); dm=field(p[2],1,31,dom=True); mo=field(p[3],1,12,M); dw=field(p[4],0,7,D,dow=True)
    z=ZoneInfo(tz); u=timezone.utc; a=after.astimezone(u); d=(after.astimezone(z)-timedelta(days=1)).date()
    for _ in range(366*30):
        if d.month in mo:
            x=d.day in dm or 'L' in dm and d.day==calendar.monthrange(d.year,d.month)[1]; y=d.isoweekday()%7 in dw
            if (x or y) if p[2]!='*' and p[4]!='*' else (x and y):
                for h in hr:
                    for m in mi:
                        w=datetime(d.year,d.month,d.day,h,m,tzinfo=z); t=w.astimezone(u)
                        if t.astimezone(z).replace(tzinfo=None)!=w.replace(tzinfo=None):
                            lo,hi=t-timedelta(days=1),t+timedelta(days=1); off=lo.astimezone(z).utcoffset()
                            while hi-lo>timedelta(seconds=1):
                                k=lo+(hi-lo)/2
                                if k.astimezone(z).utcoffset()==off: lo=k
                                else: hi=k
                            t=hi.replace(microsecond=0)
                        if t>a: return t.astimezone(z)
        d+=timedelta(days=1)
    return None
