"""Summarize optical clock captures, timestamps in monotonic nanoseconds."""
import csv
import sys
from statistics import median
from types import SimpleNamespace

def report(name, values):
    v = sorted(x/1e6 for x in values)
    if v:
        print(f'{name:22} {len(v):5} p05 {v[len(v)//20]:6.2f} p50 {median(v):6.2f} p95 {v[95*len(v)//100]:6.2f} ms')

def center(r):
    return (r.upperDraw+r.lowerDraw)//2

def analyze(path):
    with open(path, encoding='utf-8-sig') as f:
        data = [SimpleNamespace(**{k:int(v) for k,v in r.items()}) for r in csv.DictReader(f)]
    start=next(i for i,r in enumerate(data) if r.upper>=0)
    data=data[start:]
    a,b=data[0],data[-1]
    sec=(b.received-a.received)/1e9
    print(f'{len(data)} decoded, {sec:.2f}s, {(b.index-a.index)/sec:.2f} fps, {(b.serial-a.serial)/sec:.2f} draws/s')
    read=[r for r in data if r.upper>=0]
    # Reject isolated codes that reverse time vs either adjacent readable code.
    valid=[r for l,r,h in zip(read,read[1:],read[2:]) if center(l)<=center(r)<=center(h)]
    same=[r for r in valid if r.upper==r.lower]
    print('read',len(read),'ordered',len(valid),'equal rows',len(same))
    report('draw to received raw',[r.received-center(r) for r in read])
    report('draw to received',[r.received-center(r) for r in valid])
    report('equal rows only',[r.received-center(r) for r in same])
    report('draw to decoded',[r.decoded-center(r) for r in valid])
    report('draw to request',[r.requested-center(r) for r in valid])
    report('PTP success',[r.received-r.requested for r in valid])
    report('received to decoded',[r.decoded-r.received for r in valid])
    report('analysis',[r.scanEnd-r.decoded for r in data])
    report('frame interval',[y.received-x.received for x,y in zip(data,data[1:])])
    report('different row delta',[abs(r.upperDraw-r.lowerDraw) for r in valid if r.upper!=r.lower])

if __name__=='__main__':
    analyze(sys.argv[1])
