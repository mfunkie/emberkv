import sys, time
sys.path.insert(0, sys.argv[1])
from sheet import Sheet, CellError
E = CellError
def f(x, **c):
    s = Sheet()
    for k, v in c.items(): s.set(k, v)
    s.set('Z9', x); return s.get('z9')
def same(got, want):
    if isinstance(want, bool) or isinstance(got, bool): return got is want
    if isinstance(want, float): return isinstance(got,(int,float)) and abs(got-want) < 1e-9
    return got == want and not isinstance(got, bool)
def eq(*pairs):
    for g, w in pairs: assert same(g, w), (g, w)
def precedence(): eq((f('=-2^2'),-4),(f('=2^-1'),.5),(f('=2^3^2'),512),(f('=1+2*3-4/2'),5),(f('=10-3-2'),5),(f('=1+1&2+2'),'24'),(f('=1+1=2'),True),(f('=--3'),3),(f('=2*-3'),-6),(f('=8/4/2'),1))
def text(): eq((f('=1&"x"'),'1x'),(f('=1.5&""'),'1.5'),(f('="a""b"&TRUE'),'a"bTRUE'),(f('=A1&"!"'),'!'),(f('hello'),'hello'),(f(' 12 '),12),(f('=6/3&"x"'),'2x'))
def arithmetic(): eq((f('=1/0'),E('#DIV/0!')),(f('=0^-1'),E('#DIV/0!')),(f('=(-8)^0.5'),E('#VALUE!')),(f('="5"+1'),E('#VALUE!')),(f('=TRUE+1'),2),(f('=A1+1'),1),(f('=A1'),0),(f('=-"x"'),E('#VALUE!')))
def errors(): eq((f('=1/0+NOPE(1)'),E('#DIV/0!')),(f('=NOPE(1)+1/0'),E('#NAME?')),(f('="x"+1/0'),E('#DIV/0!')),(f('=1/0&"a"'),E('#DIV/0!')),(f('=1/0=1'),E('#DIV/0!')))
def compare(): eq((f('="Ab"="aB"'),True),(f('=A1=0'),True),(f('=A1=""'),True),(f('=A1=B1'),True),(f('=1="1"'),False),(f('=1<>"1"'),True),(f('=1<"1"'),E('#VALUE!')),(f('=TRUE=1'),False),(f('=A1=FALSE'),True),(f('="b">"A"'),True),(f('=1<2=TRUE'),True),(f('=TRUE<>1'),True))
def parse():
    for x in ['=','=1+','=(1','=SUM()','=IF(1)','=IF(1,2,3,4)','=IFERROR(1)','=A1:B2','=SUM(A1:B2+1)','=IF(A1:A2,1)','=1 2','=A0','="x','=foo','=SUM(1,)','=ABC1','=NOPE(A1:A2)']: assert f(x) == E('#PARSE!'), x
def aggregates():
    c = dict(A1='1',A2='x',A3='=TRUE',B1='3',B3='5')
    eq((f('=SUM(A1:B3)',**c),9),(f('=SUM(b3:a1)',**c),9),(f('=COUNT(A1:B3)',**c),3),(f('=AVERAGE(A1:B3)',**c),3),(f('=MIN(A1:B3,-1)',**c),-1),(f('=MAX(B3:A1,7)',**c),7),(f('=SUM(A3,1)',**c),2),(f('=SUM(A2,1)',**c),E('#VALUE!')),(f('=COUNT(C1,2)',**c),2),(f('=AVERAGE(C1:C3)',**c),E('#DIV/0!')),(f('=MIN(C1:C3)',**c),0),(f('=sum(1,2)'),3),(f('=COUNT(A2)',**c),E('#VALUE!')))
def range_errors(): eq((f('=SUM(A1:B2)',A2='=1/0',B1='=NOPE()'),E('#NAME?')),(f('=COUNT(A1:A2)',A2='=1/0'),E('#DIV/0!')),(f('=SUM(1/0,"x")'),E('#DIV/0!')))
def ifs(): eq((f('=IF(1,2,1/0)'),2),(f('=IF(0,1/0)'),False),(f('=IF(A1,1,2)'),2),(f('=IF("x",1,2)'),E('#VALUE!')),(f('=IF(1/0,1,2)'),E('#DIV/0!')),(f('=IFERROR(1/0,"n")'),'n'),(f('=IFERROR(3,1/0)'),3),(f('=IF(2>1,"y","n")&1'),'y1'),(f('=IFERROR(NOPE(),4)'),4))
def cycles():
    s = Sheet(); C = E('#CYCLE!')
    for k, v in dict(A1='=B1',B1='=A1+C1',C1='=IFERROR(B1,1)',D1='=IFERROR(A1,9)',E1='=A1+1',F1='=F1',G1='=IF(TRUE,1,G1)',H1='=SUM(H1:H3)').items(): s.set(k, v)
    eq(*[(s.get(k), C) for k in ('A1','B1','C1','E1','F1','G1','H1')]); eq((s.get('D1'),9))
    s.set('B1','4'); eq((s.get('A1'),4),(s.get('C1'),4),(s.get('D1'),4),(s.get('E1'),5))
def two_cycles():
    s = Sheet()
    for k, v in dict(A1='=B1+C1',B1='=A1',C1='=D1',D1='=A1',E1='=IFERROR(D1,"ok")').items(): s.set(k, v)
    for k in ('D1','C1','B1','A1'): eq((s.get(k),E('#CYCLE!')))
    eq((s.get('E1'),'ok'))
def updates():
    s = Sheet(); s.set('a1','2'); s.set('B1','=A1*2'); s.set('C1','=B1+A1'); eq((s.get('C1'),6))
    s.set('A1','5'); eq((s.get('C1'),15)); s.set('A1',''); eq((s.get('A1'),None),(s.get('C1'),0)); s.set('AA10','7'); s.set('B1','=aa10'); eq((s.get('C1'),7))
def chain():
    s = Sheet(); t = time.time(); s.set('A1','1')
    for i in range(2, 20001): s.set(f'A{i}', f'=A{i-1}+1')
    eq((s.get('A20000'),20000)); s.set('A1','2')
    for i in range(1, 20001): eq((s.get(f'A{i}'),i+1))
    assert time.time()-t < 15
def diamonds():
    s = Sheet(); s.set('A1','1'); s.set('B1','1')
    for i in range(2, 200): s.set(f'A{i}',f'=(A{i-1}+B{i-1})/2'); s.set(f'B{i}',f'=(B{i-1}+A{i-1})/2')
    eq((s.get('A199'),1))
T = [precedence,text,arithmetic,errors,compare,parse,aggregates,range_errors,ifs,cycles,two_cycles,updates,chain,diamonds]
ok = 0
for t in T:
    try: t(); ok += 1
    except BaseException as e: print('FAIL', t.__name__, repr(e)[:160])
print(f'SCORE {ok}/{len(T)}')
