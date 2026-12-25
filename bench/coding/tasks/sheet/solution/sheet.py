import re
class CellError:
    def __init__(self, code): self.code = code
    def __eq__(self, o): return isinstance(o, CellError) and o.code == self.code
    def __hash__(self): return hash(self.code)
    def __repr__(self): return self.code
class Parse(Exception): pass
TOK = re.compile(r'\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+)|"((?:[^"]|"")*)"|([A-Za-z]+\d+|[A-Za-z]+)|(<>|<=|>=|[-+*/^&=<>(),:]))')
REF = re.compile(r'([A-Z]{1,2})([1-9]\d*)$')
AGG = {'SUM','AVERAGE','MIN','MAX','COUNT'}
def col(s):
    n = 0
    for c in s: n = n*26 + ord(c)-64
    return n
def ref(s):
    m = REF.match(s.upper())
    if not m: raise Parse
    return (int(m[2]), col(m[1]))
class P:
    def __init__(self, s):
        self.t=[]; self.i=0; self.deps=[]; s=s.rstrip(); p=0
        while p < len(s):
            m = TOK.match(s, p)
            if not m: raise Parse
            k = m.lastindex; v = m[k]
            if k == 2: v = v.replace('""','"')
            self.t.append((k, v)); p = m.end()
        self.t.append((0, None))
    def op(self, *o):
        k, v = self.t[self.i]
        if k == 4 and v in o: self.i += 1; return v
    def need(self, o):
        if not self.op(o): raise Parse
    def binl(self, sub, *o):
        a = sub()
        while True:
            x = self.op(*o)
            if not x: return a
            a = ('bin', x, a, sub())
    def expr(self): return self.binl(self.cat, '=','<>','<','<=','>','>=')
    def cat(self): return self.binl(self.add, '&')
    def add(self): return self.binl(self.mul, '+','-')
    def mul(self): return self.binl(self.un, '*','/')
    def un(self):
        if self.op('-'): return ('neg', self.un())
        return self.pw()
    def pw(self):
        a = self.atom()
        if self.op('^'): return ('bin','^',a,self.un())
        return a
    def atom(self):
        k, v = self.t[self.i]; self.i += 1
        if k == 1: return ('v', float(v))
        if k == 2: return ('v', v)
        if k == 4 and v == '(':
            e = self.expr(); self.need(')'); return e
        if k != 3: raise Parse
        u = v.upper()
        if self.op('('):
            args = []
            if not self.op(')'):
                while True:
                    args.append(self.arg(u in AGG))
                    if self.op(')'): break
                    self.need(',')
            n = len(args)
            if u in AGG and n < 1 or u == 'IF' and n not in (2,3) or u == 'IFERROR' and n != 2: raise Parse
            return ('fn', u, args)
        if u in ('TRUE','FALSE'): return ('v', u == 'TRUE')
        r = ref(u); self.deps.append(r); return ('ref', r)
    def arg(self, agg):
        if agg and self.t[self.i][0] == 3 and self.t[self.i+1] == (4, ':'):
            a = ref(self.t[self.i][1]); self.i += 2
            if self.t[self.i][0] != 3: raise Parse
            b = ref(self.t[self.i][1]); self.i += 1
            cells = [(r,c) for r in range(min(a[0],b[0]),max(a[0],b[0])+1) for c in range(min(a[1],b[1]),max(a[1],b[1])+1)]
            self.deps += cells; return ('range', cells)
        return self.expr()
def num(v):
    if v is None: return 0
    if isinstance(v, bool): return int(v)
    return CellError('#VALUE!') if isinstance(v, str) else v
def kind(v): return 'b' if isinstance(v, bool) else 's' if isinstance(v, str) else 'n'
def text(v):
    if v is None: return ''
    if isinstance(v, bool): return 'TRUE' if v else 'FALSE'
    if isinstance(v, str): return v
    return str(int(v)) if v == int(v) else repr(v)
class Sheet:
    def __init__(self): self.f = {}; self.vals = None
    def set(self, cell, s):
        c = ref(cell); self.vals = None
        if s == '': self.f.pop(c, None); return
        if s.startswith('='):
            try:
                p = P(s[1:]); t = p.expr()
                if p.t[p.i][0] != 0: raise Parse
                self.f[c] = (t, list(dict.fromkeys(p.deps)))
            except Parse: self.f[c] = (('v', CellError('#PARSE!')), [])
            return
        try: v = float(s)
        except ValueError: v = s
        self.f[c] = (('v', v), [])
    def get(self, cell):
        if self.vals is None: self.calc()
        return self.vals.get(ref(cell))
    def calc(self):
        self.vals = {}; idx = {}; low = {}; on = set(); st = []; n = 0
        for root in self.f:
            if root in idx: continue
            work = [(root, iter(self.f[root][1]))]; idx[root] = low[root] = n; n += 1; st.append(root); on.add(root)
            while work:
                c, it = work[-1]
                for d in it:
                    if d not in self.f: continue
                    if d not in idx:
                        idx[d] = low[d] = n; n += 1; st.append(d); on.add(d); work.append((d, iter(self.f[d][1]))); break
                    if d in on: low[c] = min(low[c], idx[d])
                else:
                    work.pop()
                    if work: low[work[-1][0]] = min(low[work[-1][0]], low[c])
                    if low[c] == idx[c]:
                        comp = []
                        while True:
                            x = st.pop(); on.discard(x); comp.append(x)
                            if x == c: break
                        if len(comp) > 1 or c in self.f[c][1]:
                            for x in comp: self.vals[x] = CellError('#CYCLE!')
                        else:
                            v = self.ev(self.f[c][0]); self.vals[c] = 0 if v is None else v
    def ev(self, t):
        k = t[0]
        if k == 'v': return t[1]
        if k == 'ref': return self.vals.get(t[1])
        if k == 'neg':
            v = num(self.ev(t[1])); return v if isinstance(v, CellError) else -v
        if k == 'bin': return self.bin(t[1], self.ev(t[2]), self.ev(t[3]))
        name, args = t[1], t[2]
        if name == 'IFERROR':
            v = self.ev(args[0]); return self.ev(args[1]) if isinstance(v, CellError) else v
        if name == 'IF':
            v = num(self.ev(args[0]))
            if isinstance(v, CellError): return v
            return self.ev(args[1]) if v != 0 else self.ev(args[2]) if len(args) > 2 else False
        if name not in AGG: return CellError('#NAME?')
        ns = []
        for a in args:
            if a[0] == 'range':
                for c in a[1]:
                    v = self.vals.get(c)
                    if isinstance(v, CellError): return v
                    if v is not None and kind(v) == 'n': ns.append(v)
            else:
                v = num(self.ev(a))
                if isinstance(v, CellError): return v
                ns.append(v)
        if name == 'COUNT': return len(ns)
        if name == 'SUM': return sum(ns)
        if not ns: return CellError('#DIV/0!') if name == 'AVERAGE' else 0
        return sum(ns)/len(ns) if name == 'AVERAGE' else min(ns) if name == 'MIN' else max(ns)
    def bin(self, o, a, b):
        if isinstance(a, CellError): return a
        if isinstance(b, CellError): return b
        if o == '&': return text(a) + text(b)
        if o in '+-*/^':
            a = num(a); b = num(b)
            if isinstance(a, CellError): return a
            if isinstance(b, CellError): return b
            if o == '+': return a+b
            if o == '-': return a-b
            if o == '*': return a*b
            if o == '/': return a/b if b else CellError('#DIV/0!')
            if a == 0 and b < 0: return CellError('#DIV/0!')
            try: r = a**b
            except OverflowError: return CellError('#VALUE!')
            return CellError('#VALUE!') if isinstance(r, complex) else r
        if a is None and b is None: a = b = 0
        z = {'n':0,'s':'','b':False}
        if a is None: a = z[kind(b)]
        if b is None: b = z[kind(a)]
        if kind(a) != kind(b): return o == '<>' if o in ('=','<>') else CellError('#VALUE!')
        if isinstance(a, str): a = a.lower(); b = b.lower()
        return {'=':a==b,'<>':a!=b,'<':a<b,'<=':a<=b,'>':a>b,'>=':a>=b}[o]
