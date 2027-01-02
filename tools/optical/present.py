import csv, sys
from analyze import report

def measure(capture, frames, latency):
    # Join by exact GPU completion fence, then require the draw to fall
    # within the frame's HWUI draw interval. Ignore pending present fences.
    sf = {}
    for line in open(latency):
        if len(line.split()) == 3:
            queued, present, ready = map(int,line.split())
            if 0 < queued <= ready <= present < queued+200_000_000:
                sf[ready] = present
    intervals = {}
    for row in csv.reader(open(frames)):
        if len(row)<22 or row[0]!='0': continue
        start, end, ready = map(int,(row[8],row[13],row[20]))
        if ready in sf and start < end < ready:
            intervals[start] = (end,sf[ready])
    def match(t):
        return next((p for s,(e,p) in intervals.items() if s<=t<=e),None)
    rows=[list(map(int,r)) for r in list(csv.reader(open(capture)))[1:]]
    read=[r for r in rows if r[4]>=0]
    pairs=[]
    for l,r,h in zip(read,read[1:],read[2:]):
        if not sum(l[6:8])<=sum(r[6:8])<=sum(h[6:8]): continue
        a,b=match(r[6]),match(r[7])
        if a and b and max(a,b)<r[2]:
            pairs.append((sum(r[6:8])//2,(a+b)//2,r[2],r[3],a==b))
    print(len(intervals),'presented frames')
    report('draw to present',[p-t for t,p,r,d,s in pairs])
    report('draw to received',[r-t for t,p,r,d,s in pairs])
    report('present to received',[r-p for t,p,r,d,s in pairs])
    report('equal rows only',[r-p for t,p,r,d,s in pairs if s])
    report('present to decoded',[d-p for t,p,r,d,s in pairs])

if __name__=='__main__':
    measure(*sys.argv[1:])
