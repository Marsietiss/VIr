"""Tests of equiv_views: a positive control and must-fail cases (python -I test_equiv_views.py)."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

HEAD = """
  %2 = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, %dx.types.ResBind { i32 0, i32 0, i32 0, i8 2 }, i32 0, i1 false)
  %3 = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %2, %dx.types.ResourceProperties { i32 13, i32 32 })  ; AnnotateHandle(res,props)  resource: CBuffer
  %4 = call %dx.types.CBufRet.i32 @dx.op.cbufferLoadLegacy.i32(i32 59, %dx.types.Handle %3, i32 1)  ; CBufferLoadLegacy(handle,regIndex)
  %13 = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, %dx.types.ResBind { i32 252, i32 252, i32 1, i8 0 }, i32 252, i1 false)
  %14 = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %13, %dx.types.ResourceProperties { i32 11, i32 0 })  ; AnnotateHandle(res,props)  resource: ByteAddressBuffer
"""


def entry(n, comp, byte, kind):
    """One table entry of user-data dword 4 + comp at `byte`, read as the translator writes it."""
    base = f"%{n}0 = extractvalue %dx.types.CBufRet.i32 %4, {comp}\n"
    place = f"%{n}1 = add i32 %{n}0, {byte}\n" if byte else f"%{n}1 = lshr i32 %{n}0, 0\n"
    return base + place + f"""
  %{n}2 = lshr i32 %{n}1, 5
  %{n}3 = shl i32 %{n}2, 2
  %{n}4 = call i32 @dx.op.binary.i32(i32 40, i32 %{n}3, i32 2147483584)  ; UMin(a,b)
  %{n}5 = call %dx.types.ResRet.f32 @dx.op.rawBufferLoad.f32(i32 139, %dx.types.Handle %14, i32 %{n}4, i32 undef, i8 1, i32 4)  ; RawBufferLoad
  %{n}6 = extractvalue %dx.types.ResRet.f32 %{n}5, 0
  %{n}7 = bitcast float %{n}6 to i32
  %{n}8 = icmp ne i32 %{n}7, 0
  %{n}9 = select i1 %{n}8, i32 606783, i32 %{n}7
  %{n}a = call i32 @dx.op.binary.i32(i32 40, i32 %{n}9, i32 999999)  ; UMin(a,b)
  %{n}b = call %dx.types.Handle @dx.op.createHandleFromHeap(i32 218, i32 %{n}a, i1 false, i1 false)  ; CreateHandleFromHeap
  %{n}c = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %{n}b, %dx.types.ResourceProperties {{ i32 2, i32 1033 }})  ; AnnotateHandle(res,props)  resource: {kind}
"""


# A slot taken from data (a word of another buffer), not from the table list.
FROM_DATA = """
  %900 = call %dx.types.ResRet.f32 @dx.op.rawBufferLoad.f32(i32 139, %dx.types.Handle %10c, i32 16, i32 undef, i8 1, i32 4)  ; RawBufferLoad
  %901 = extractvalue %dx.types.ResRet.f32 %900, 0
  %902 = bitcast float %901 to i32
  %903 = call %dx.types.Handle @dx.op.createHandleFromHeap(i32 218, i32 %902, i1 false, i1 false)  ; CreateHandleFromHeap
  %904 = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %903, %dx.types.ResourceProperties { i32 2, i32 1033 })  ; AnnotateHandle(res,props)  resource: Texture2D<4xF32>
"""


def tool(text, *more):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.txt")
        open(path, "w", encoding="utf-8").write(text)
        extra = []
        if more:
            ref = os.path.join(d, "ref.txt")
            open(ref, "w", encoding="utf-8").write(more[0])
            extra = ["--compare", ref]
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "equiv_views.py"), path, *extra], capture_output=True, text=True)
        return r.returncode, r.stdout


def run():
    failed = []

    def check(name, cond):
        print(("ok   " if cond else "FAIL ") + name)
        if not cond:
            failed.append(name)

    good = HEAD + entry(10, 0, 0, "ByteAddressBuffer") + entry(20, 0, 608, "Texture2D<4xF32>") + entry(30, 1, 288, "RWTexture2D<4xF32>")
    want = ["4 0 ByteAddressBuffer", "4 608 Texture2D<4xF32>", "5 288 RWTexture2D<4xF32>"]
    code, out = tool(good)
    check("three entries traced, in order, exit 0", code == 0 and [l for l in out.splitlines() if l[:1].isdigit()] == want)
    code, out = tool(good, "\n".join(want) + "\n# a comment\n")
    check("the same list as a reviewed file (a zero= field left aside)", code == 0 and "# same 3 entries" in out)
    code, out = tool(good, "4 0 ByteAddressBuffer zero=8,12\n4 608 Texture2D<4xF32>\n5 288 RWTexture2D<4xF32>\n")
    check("zero= places of the reviewed file are not compared", code == 0)
    # Must fail: a slot computed from data is reported, not listed, and the exit code says so.
    code, out = tool(good + FROM_DATA)
    check("planted slot from data: UNTRACED, exit 1", code == 1 and "UNTRACED %903 Texture2D<4xF32>" in out and [l for l in out.splitlines() if l[:1].isdigit()] == want)
    # Must fail: one entry bound as two kinds.
    code, out = tool(good + entry(40, 0, 608, "Texture3D<4xF32>"))
    check("planted second kind at one entry: CONFLICT, exit 1", code == 1 and "CONFLICT 4 608" in out)
    # Must fail: a reviewed file with another kind or a missing entry.
    code, out = tool(good, "4 0 ByteAddressBuffer\n4 608 Texture3D<4xF32>\n5 288 RWTexture2D<4xF32>\n")
    check("planted other kind in the reviewed file: DIFFERENT, exit 1", code == 1 and "only in the translation: 4 608 Texture2D<4xF32>" in out)
    code, out = tool(good, "4 0 ByteAddressBuffer\n5 288 RWTexture2D<4xF32>\n")
    check("planted missing entry in the reviewed file: DIFFERENT, exit 1", code == 1 and "DIFFERENT" in out)
    return failed


if __name__ == "__main__":
    bad = run()
    sys.exit(1 if bad else 0)
