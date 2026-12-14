"""The glass reflections' ray cull, ours: two forms of the title's two cull programs (03e3e26783a5799b,
88def822f75bd744), made from the launch's own translation with one value changed, so the rest stays the title's.

The title gives each screen tile a level (keep 1 to 4 quarters of its rays, by a budget) and picks the pixels by
frame >> 2 and frame >> 3: a pixel of a glass pane loses its ray for 4, 8 or 12 frames in a row, then has it again.
- all:    the glass path (1) keeps every ray, up to MOST rays wanted in the dispatch (past it: the title's rule)
- spread: the glass path drops as many rays, by (frame + (frame >> 2)) & 3, so never long in a row: at a fixed level 1 frame (three
          quarters kept), 2 (half) or 6 (a quarter) at most, where the title has 4, 8 and 12
- same:   nothing changed, the control of the assembly
Both are deviations from the title, named ours; the other two paths are untouched.

  python build.py <folder>: reads <folder>/dump/La.dxil and Lb.dxil (03e3e267 and 88def822 as a launch translates them:
  `equiv_dump_translation` with LARP_EQUIV_LAUNCH_NV=1 and the game's translator switches), writes
  <folder>/out/<form>/[heap-2097152/]<hash>.compute.dxil. Test: emit/glass_cull_tests.rs (LARP_GLASS_CULL=<folder>).
No title code is kept here; the folder stays out of the tree."""
import ctypes as C, re, subprocess, sys, uuid, pathlib, difflib
K=r'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64'
H=pathlib.Path(sys.argv[1]); DXC=K+r'\dxc.exe'
dxil=C.WinDLL(K+r'\dxil.dll'); comp=C.WinDLL(K+r'\dxcompiler.dll')
def G(s): return (C.c_byte*16).from_buffer_copy(uuid.UUID(s).bytes_le)
def make(dll,cls,iid):
    p=C.c_void_p(); r=dll.DxcCreateInstance(G(cls),G(iid),C.byref(p)); assert r==0,hex(r&0xffffffff); return p
def call(p,i,*a,t=()):
    vt=C.cast(C.cast(p,C.POINTER(C.c_void_p))[0],C.POINTER(C.c_void_p)); return C.WINFUNCTYPE(C.c_long,C.c_void_p,*t)(vt[i])(p,*a)
P=C.c_void_p; PP=C.POINTER(P); U=C.c_uint32
lib=make(comp,'6245D6AF-66E0-48FD-80B4-4D271796748C','e5204dc7-d18c-4c3c-bdfb-851673980fe7')
asm=make(comp,'D728DB68-F903-4F80-94CD-DCCF76EC7151','091f7a26-1c1f-4948-904b-e6e3a8a771d5')
val=make(dxil,'8CA3E215-F728-4CF3-8CDD-88AF917587A1','A6E82BD2-1FD7-4826-9811-2857E797F49A')
MOST=1500000   # a dispatch runs at most 65,535 groups of 32 rays (2,097,120); groups are not all full
KEEP=[]
def blob(b,cp=0,copy=7):
    KEEP.append(b); o=P(); r=call(lib,copy,b,len(b),cp,C.byref(o),t=(C.c_char_p,U,U,PP)); assert r==0,hex(r&0xffffffff); return o
def data(p):
    vt=C.cast(C.cast(p,PP)[0],PP); a=C.WINFUNCTYPE(P,P)(vt[3])(p); n=C.WINFUNCTYPE(C.c_size_t,P)(vt[4])(p); return C.string_at(a,n)
def result(r):
    s=C.c_long(); call(r,3,C.byref(s),t=(C.POINTER(C.c_long),)); e=P(); call(r,5,C.byref(e),t=(PP,)); b=P(); call(r,4,C.byref(b),t=(PP,))
    return s.value,(data(e).decode('utf8','replace') if e else ''),b
def assemble(text):
    r=P(); h=call(asm,3,blob(text.encode(),65001,6),C.byref(r),t=(P,PP)); assert h==0,hex(h&0xffffffff)
    s,e,b=result(r); assert s==0,e
    raw=data(b); src=blob(raw); r=P(); h=call(val,3,src,1,C.byref(r),t=(P,U,PP)); assert h==0,hex(h&0xffffffff)
    s,e,_=result(r); assert s==0,'validator: '+e
    out=data(src); assert out[4:20]!=bytes(16),'not signed'; return out
def dis(b,name):
    f=H/'tmp'/name; f.parent.mkdir(exist_ok=True); f.write_bytes(b); return subprocess.run([DXC,'-dumpbin',str(f)],capture_output=True,text=True,check=True).stdout
def body(t): return '\n'.join(l.split('  ;')[0].rstrip() for l in t[t.index('target datalayout'):].splitlines())
def one(p,t):
    m=re.findall(p,t); assert len(m)==1,(p,len(m)); return m[0]
def patch(t,mode):
    cb=one(r'(%\d+) = call %dx\.types\.CBufRet\.i32 @dx\.op\.cbufferLoadLegacy\.i32\(i32 59, %dx\.types\.Handle %3, i32 1\)',t)
    path=one(re.escape(f'extractvalue %dx.types.CBufRet.i32 {cb}, 2').join([r'(%\d+) = ',r'\n']),t)          # user data dword 6 = s6
    f,s2=one(r'(?:)(%\d+) = lshr i32 (%\d+), 3\n',t)[::-1]
    x2=one(rf'(%\d+) = lshr i32 {f}, 2\n',t)
    if mode=='all':
        cmp3,bit,keep=one(r'(%\d+) = icmp eq i32 3, %\d+\n(?:  %\d+ = select [^\n]*\n)?  (%\d+) = or i1 (?:%\d+), %\d+\n  br i1 %\d+, label %\d+, label %\d+\n\n; <label>:\d+ +; preds = [^\n]*\n  (%\d+) = add i32 %\d+, 384\n',t)
        line=one(rf'(  {bit} = or i1 {cmp3}, %\d+\n)',t); other=line.strip().split(', ')[1]
        z=one(r'(%\d+) = call i32 @dx\.op\.binary\.i32\(i32 40, i32 0, i32 134217727\)',t)                   # element 0 of +0x20: the path's rays wanted
        r=one(rf'(%\d+) = call %dx\.types\.ResRet\.f32 @dx\.op\.bufferLoad\.f32\(i32 68, %dx\.types\.Handle %\d+, i32 {z}, i32 undef\)',t)
        v=one(rf'(%\d+) = extractvalue %dx\.types\.ResRet\.f32 {r}, 0\n',t); n=one(rf'(%\d+) = bitcast float {v} to i32\n',t)
        return t.replace(line,f'  %glass = icmp eq i32 {path}, 1\n  %fits = icmp ule i32 {n}, {MOST}\n  %free = and i1 %glass, %fits\n  %keepall = or i1 {cmp3}, %free\n  {bit} = or i1 %keepall, {other}\n')
    if mode=='spread':
        a=f'  {x2} = lshr i32 {f}, 2\n'; b=f'  {s2} = lshr i32 {f}, 3\n'; assert t.count(a)==1 and t.count(b)==1 and a+b in t
        return t.replace(a+b,f'  %glass = icmp eq i32 {path}, 1\n  %t2 = lshr i32 {f}, 2\n  %t3 = lshr i32 {f}, 3\n  %o2 = add i32 {f}, %t2\n  %o3 = lshr i32 %o2, 1\n'
                              f'  {x2} = select i1 %glass, i32 %o2, i32 %t2\n  {s2} = select i1 %glass, i32 %o3, i32 %t3\n')
    return t
if __name__=='__main__':
    for n,h in (('a','03e3e26783a5799b'),('b','88def822f75bd744')):
        t=dis((H/'dump'/f'L{n}.dxil').read_bytes(),f'L{n}.dxil'); t=t[t.index('target datalayout'):]
        for heap,(sub,u) in {'':('',t),'wide':('heap-2097152',re.sub(r'\b999999\b','2097151',re.sub(r'\b606783\b','1703935',t)))}.items():
            ref=body(u)
            for mode in ('same','all','spread'):
                o=assemble(patch(u,mode)); d=body(dis(o,f'{n}-{mode}{heap}.dxil')); df=[l for l in difflib.unified_diff(ref.splitlines(),d.splitlines(),n=0,lineterm='') if l[0] in '+-' and l[1] not in '+-']
                to=H/'out'/mode/sub; to.mkdir(parents=True,exist_ok=True); (to/f'{h}.compute.dxil').write_bytes(o)
                print(h,mode,sub,len(o),'bytes; lines changed against the launch translation:',len(df)); assert (mode=='same')==(not df)
