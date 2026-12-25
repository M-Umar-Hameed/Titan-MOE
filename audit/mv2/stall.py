# sums the compiler's wait cycles in a Maxwell kernel (control words of the machine code)
import re,sys
f=sys.argv[1]; on=False; ctl=[]; rows=[]
for l in open('mv2.sass',errors='replace'):
    if 'Function :' in l: on = f in l; continue
    if not on: continue
    m=re.match(r'^\s+/\*\s*(0x[0-9a-f]{16})\s*\*/\s*$',l)
    if m:
        w=int(m.group(1),16); ctl=[(w>>(21*i))&0x1fffff for i in range(3)]; continue
    m=re.match(r'^\s+/\*([0-9a-f]+)\*/\s+(.*?);',l)
    if m and ctl:
        c=ctl.pop(0); rows.append((int(m.group(1),16),c&15,(c>>4)&1,(c>>5)&7,(c>>8)&7,(c>>11)&63,m.group(2).strip()))
a,b=(int(x,16) for x in sys.argv[2:4]) if len(sys.argv)>3 else (0,1<<30)
sel=[r for r in rows if a<=r[0]<=b]
from collections import Counter,defaultdict
t=defaultdict(lambda:[0,0])
for r in sel:
    k=re.sub(r'^@\S+\s+','',r[6]).split()[0].split('.')[0]; t[k][0]+=1; t[k][1]+=r[1]
print(len(sel),'instructions',sum(r[1] for r in sel),'wait cycles')
for k,v in sorted(t.items(),key=lambda x:-x[1][1])[:12]: print(f'{k:8} {v[0]:5} {v[1]:6}  avg {v[1]/v[0]:.2f}')
if len(sys.argv)>4:
    for r in sel[:int(sys.argv[4])]: print(f'{r[0]:05x} stall {r[1]:2} y{r[2]} wb{r[3]} rb{r[4]} wait{r[5]:02x} {r[6]}')
