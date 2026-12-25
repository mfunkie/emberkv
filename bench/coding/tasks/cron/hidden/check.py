import sys
sys.path.insert(0, sys.argv[1])
from cron import next_fire
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
NY='America/New_York'
def at(s, tz=NY, fold=0): return datetime.fromisoformat(s).replace(tzinfo=ZoneInfo(tz), fold=fold)
def go(e, a, want, tz=NY, fold=0, wfold=0):
    r = next_fire(e, a if isinstance(a, datetime) else at(a, tz, fold), tz)
    if want is None: assert r is None, r; return
    w = at(want, tz, wfold); assert r is not None and r.astimezone(timezone.utc) == w.astimezone(timezone.utc) and r.replace(tzinfo=None) == w.replace(tzinfo=None), (e, r, w)
    assert getattr(r.tzinfo,'key',None) == tz, r.tzinfo
def basic(): go('*/15 * * * *','2025-01-01T00:00','2025-01-01T00:15'); go('0 9 * * MON-fri','2025-01-03T09:00','2025-01-06T09:00'); go('30 4 1,15 * *','2025-01-01T04:30:01','2025-01-15T04:30'); go('0 0 1 jan *','2025-01-01T00:00','2026-01-01T00:00'); go('5 4 * * *','2025-06-01T04:04:59','2025-06-01T04:05')
def steps(): go('10/20 * * * *','2025-01-01T00:30','2025-01-01T00:50'); go('10/20 * * * *','2025-01-01T00:50','2025-01-01T01:10'); go('10-40/15 * * * *','2025-01-01T00:25','2025-01-01T00:40'); go('0 0 */10 * *','2025-01-01T00:00','2025-01-11T00:00'); go('0 0 * */5 *','2025-01-31T12:00','2025-06-01T00:00')
def sunday(): go('0 0 * * 7','2025-01-01T00:00','2025-01-05T00:00'); go('0 0 * * 0','2025-01-01T00:00','2025-01-05T00:00'); go('0 0 * * 5-7','2025-01-04T00:00','2025-01-05T00:00'); go('0 0 * * FRI-MON','2025-01-05T00:00','2025-01-06T00:00'); go('0 0 * * FRI-MON','2025-01-06T00:00','2025-01-10T00:00')
def either(): go('0 0 13 * FRI','2025-01-01T00:00','2025-01-03T00:00'); go('0 0 13 * FRI','2025-01-10T00:00','2025-01-13T00:00'); go('0 0 */2 * MON','2025-01-05T00:00','2025-01-06T00:00'); go('0 0 * * */2','2025-01-05T00:00','2025-01-07T00:00')
def last(): go('0 0 L * *','2025-02-01T00:00','2025-02-28T00:00'); go('0 0 L 2 *','2027-03-01T00:00','2028-02-29T00:00'); go('0 0 15,L * *','2025-04-15T00:00','2025-04-30T00:00')
def rare(): go('0 0 29 2 *','2025-01-01T00:00','2028-02-29T00:00'); go('0 0 30 2 *','2025-01-01T00:00',None); go('0 0 29 2 *','2096-03-01T00:00','2104-02-29T00:00'); go('0 0 31 4,6 *','2025-01-01T00:00',None)
def gap(): go('30 2 * * *','2025-03-08T12:00','2025-03-09T03:00'); go('*/20 2 * * *','2025-03-09T03:00','2025-03-10T02:00'); go('0,30 2,3 * * *','2025-03-09T01:00','2025-03-09T03:00'); go('0,30 2,3 * * *','2025-03-09T03:00','2025-03-09T03:30')
def fold(): go('30 1 * * *','2025-11-02T00:00','2025-11-02T01:30'); go('30 1 * * *','2025-11-02T01:30','2025-11-03T01:30'); go('30 1 * * *','2025-11-02T01:10','2025-11-03T01:30',fold=1); go('*/30 * * * *','2025-11-02T01:30','2025-11-02T02:00'); go('0 2 * * *','2025-11-02T01:45','2025-11-02T02:00',fold=1)
def odd_zones(): go('15 2 * * *','2025-10-05T00:00','2025-10-05T02:30','Australia/Lord_Howe'); go('30 0 * * *','2025-09-06T12:00','2025-09-07T01:00','America/Santiago'); go('0 12 * * *','2011-12-29T13:00','2011-12-31T00:00','Pacific/Apia')
def other_zone(): go('0 9 * * *',datetime(2025,7,1,13,0,tzinfo=timezone.utc),'2025-07-02T09:00'); go('0 9 * * *',datetime(2025,7,1,12,59,tzinfo=timezone.utc),'2025-07-01T09:00'); go('0 0 * * *',datetime(2025,7,1,3,0,tzinfo=timezone(timedelta(hours=9))),'2025-07-01T00:00')
def invalid():
    for e in ['','* * * *','* * * * * *','60 * * * *','* 24 * * *','* * 0 * *','* * 32 * *','* * * 13 *','* * * * 8','*/0 * * * *','5-1 * * * *','a * * * *','1, * * * *','-1 * * * *','1-2-3 * * * *','* * * MON *','* * * * JAN','L * * * *','* * * * L','1/ * * * *','*/-5 * * * *','+5 * * * *','* * L/2 * *','* * 1-L * *']:
        try: next_fire(e, at('2025-01-01T00:00'), NY)
        except ValueError: continue
        raise AssertionError('accepted '+e)
T=[basic,steps,sunday,either,last,rare,gap,fold,odd_zones,other_zone,invalid]
ok=0
for t in T:
    try: t(); ok+=1
    except BaseException as e: print('FAIL',t.__name__,repr(e)[:200])
print(f'SCORE {ok}/{len(T)}')
