"""Beat the slime mould: greedy coverage/detour network design.
Backbone = TSP tour of peaks (no bridges), then greedily add candidate
chords (Delaunay + pairs within 14 km between peaks and population-weighted
k-means centres) by coverage gain + detour reduction per km, then prune
redundant edges while holding coverage, detour and bridge limits.
Three fixed seeds are tried and the shortest valid network kept.
"""
import json, math, sys, heapq
import numpy as np
from scipy.spatial import Delaunay, cKDTree

def kmeans(people, k, iters=60, seed=1):
    rng=np.random.default_rng(seed)
    # weighted sample init
    p=people[:,2]/people[:,2].sum()
    idx=rng.choice(len(people),size=k,replace=False,p=p)
    C=people[idx,:2].copy()
    for _ in range(iters):
        d=((people[:,:2,None]-C.T[None])**2).sum(1)
        a=d.argmin(1)
        for j in range(k):
            m=a==j
            if m.any(): C[j]=(people[m,:2]*people[m,2:3]).sum(0)/people[m,2].sum()
    return C


def bridges_peak(nodes_n, edges, sel, peak_set):
    adj=[[] for _ in range(nodes_n)]
    for ei,(a,b) in enumerate(edges):
        if sel[ei]: adj[a].append((b,ei)); adj[b].append((a,ei))
    # iterative DFS lowlink
    disc=[-1]*nodes_n; low=[0]*nodes_n; parent=[-1]*nodes_n; timer=[0]; bridges=[]
    sys.setrecursionlimit(10000)
    def dfs(u):
        disc[u]=low[u]=timer[0]; timer[0]+=1
        for v,ei in adj[u]:
            if disc[v]==-1:
                parent[v]=u; dfs(v); low[u]=min(low[u],low[v])
                if low[v]>disc[u]: bridges.append(ei)
            elif v!=parent[u]:
                low[u]=min(low[u],disc[v])
    for i in range(nodes_n):
        if disc[i]==-1: dfs(i)
    return bridges, adj

def peak_bridge_len(nodes, edges, sel, peaks):
    # length of bridges whose removal separates peaks: bridge in graph and both sides contain peak
    br,adj=bridges_peak(len(nodes),edges,sel,set(peaks))
    if not br: return 0.0, br
    # components without bridges
    brset=set(br); comp=[-1]*len(nodes); c=0
    for i in range(len(nodes)):
        if comp[i]>=0: continue
        stack=[i]; comp[i]=c
        while stack:
            u=stack.pop()
            for v,ei in adj[u]:
                if ei not in brset and comp[v]<0: comp[v]=c; stack.append(v)
        c+=1
    # bridge tree peak counts
    from collections import defaultdict, deque
    tree=defaultdict(list)
    for ei in br:
        a,b=edges[ei]; tree[comp[a]].append((comp[b],ei)); tree[comp[b]].append((comp[a],ei))
    held=[0]*c
    for p in peaks: held[comp[p]]+=1
    total=sum(held); bad=0.0
    # root each tree
    seen=[False]*c
    for s in range(c):
        if seen[s] or not tree[s]: continue
        order=[]; stack=[s]; seen[s]=True; par={s:-1}
        while stack:
            u=stack.pop(); order.append(u)
            for v,ei in tree[u]:
                if not seen[v]: seen[v]=True; par[v]=u; stack.append(v)
        sub={u:held[u] for u in order}
        for u in reversed(order):
            if par[u]>=0:
                sub[par[u]]+=sub[u]
                if 0<sub[u]<total:
                    ei=[e for v,e in tree[u] if v==par[u]][0]
                    bad+=math.dist(nodes[edges[ei][0]],nodes[edges[ei][1]])
    return bad, br

def detour(nodes, edges, sel, peaks):
    adj=[[] for _ in range(len(nodes))]
    for ei,(a,b) in enumerate(edges):
        if sel[ei]:
            w=math.dist(nodes[a],nodes[b]); adj[a].append((b,w)); adj[b].append((a,w))
    vals=[]
    for i,p in enumerate(peaks):
        dist={p:0}; pq=[(0,p)]
        while pq:
            d,u=heapq.heappop(pq)
            if d>dist.get(u,1e18): continue
            for v,w in adj[u]:
                if d+w<dist.get(v,1e18): dist[v]=d+w; heapq.heappush(pq,(d+w,v))
        for q in peaks[i+1:]:
            if q not in dist: return 99
            vals.append(dist[q]/math.dist(nodes[p],nodes[q]))
    return float(np.mean(vals))


def tour(pts):
    n=len(pts); un=set(range(1,n)); route=[0]
    while un:
        last=route[-1]; nxt=min(un,key=lambda j:math.dist(pts[last],pts[j])); route.append(nxt); un.remove(nxt)
    def length(r): return sum(math.dist(pts[r[i]],pts[r[(i+1)%n]]) for i in range(n))
    improved=True
    while improved:
        improved=False
        for i in range(n-1):
            for j in range(i+2,n):
                if i==0 and j==n-1: continue
                a,b=route[i],route[i+1]; c,d=route[j],route[(j+1)%n]
                if math.dist(pts[a],pts[c])+math.dist(pts[b],pts[d]) < math.dist(pts[a],pts[b])+math.dist(pts[c],pts[d])-1e-9:
                    route[i+1:j+1]=reversed(route[i+1:j+1]); improved=True
    return route, length(route)

def build(city,k=200,cov_target=0.755,det_target=1.32,w_det=2.0,seed=1):
    people=np.array(city['people'],float); peaks=np.array(city['peaks'],float)
    C=kmeans(people,k,seed=seed) if k else np.empty((0,2))
    nodes=np.vstack([peaks,C]); peak_ids=list(range(len(peaks)))
    tri=Delaunay(nodes); eset=set()
    for s in tri.simplices:
        for i in range(3):
            a,b=int(s[i]),int(s[(i+1)%3]); eset.add((min(a,b),max(a,b)))
    tree=cKDTree(nodes)
    for a,b in tree.query_pairs(14.0): eset.add((min(a,b),max(a,b)))
    # add tour edges (may not be Delaunay)
    route,tl=tour(peaks)
    for i in range(len(route)):
        a,b=route[i],route[(i+1)%len(route)]; eset.add((min(a,b),max(a,b)))
    edges=list(eset); eidx={e:i for i,e in enumerate(edges)}
    elen=np.array([math.dist(nodes[a],nodes[b]) for a,b in edges])
    samples=[]; owner=[]
    for ei,(a,b) in enumerate(edges):
        m=max(2,int(elen[ei]/0.2)+1)
        samples.append(nodes[a]+(nodes[b]-nodes[a])*np.linspace(0,1,m)[:,None]); owner+=[ei]*m
    samples=np.vstack(samples); owner=np.array(owner)
    pairs=cKDTree(samples).query_ball_point(people[:,:2],1.0)
    edge_people=[[] for _ in edges]
    for pi,ps in enumerate(pairs):
        for e in set(owner[ps]) if ps else []: edge_people[e].append(pi)
    total=people[:,2].sum(); covered=np.zeros(len(people),bool); cov=0.0
    sel=np.zeros(len(edges),bool)
    for i in range(len(route)):
        a,b=route[i],route[(i+1)%len(route)]; sel[eidx[(min(a,b),max(a,b))]]=True
    for ei in np.where(sel)[0]:
        for p in edge_people[ei]:
            if not covered[p]: covered[p]=True; cov+=people[p,2]
    cov/=total
    # greedy add: benefit = cov_gain + w_det * detour_reduction_approx
    # detour approx: for edge (a,b), shortcut value via current distances from a,b to peaks? compute peak dist matrix each round
    def peak_dists():
        adj=[[] for _ in range(len(nodes))]
        for ei,(a,b) in enumerate(edges):
            if sel[ei]: adj[a].append((b,elen[ei])); adj[b].append((a,elen[ei]))
        D=np.full((len(peaks),len(nodes)),1e18)
        for i,p in enumerate(peak_ids):
            dist={p:0}; pq=[(0,p)]
            while pq:
                d,u=heapq.heappop(pq)
                if d>dist.get(u,1e18): continue
                for v,w in adj[u]:
                    if d+w<dist.get(v,1e18): dist[v]=d+w; heapq.heappush(pq,(d+w,v))
            for u,d in dist.items(): D[i,u]=d
        return D
    straight=np.array([[math.dist(peaks[i],peaks[j]) for j in range(len(peaks))] for i in range(len(peaks))])
    while cov<cov_target:
        D=peak_dists(); cur_det=np.mean([D[i,peak_ids[j]]/straight[i,j] for i in range(len(peaks)) for j in range(i+1,len(peaks))])
        best=None
        incomp=np.zeros(len(nodes),bool)
        for ei2,(a2,b2) in enumerate(edges):
            if sel[ei2]: incomp[a2]=incomp[b2]=True
        for ei,(a,b) in enumerate(edges):
            if sel[ei]: continue
            if not (incomp[a] or incomp[b]): continue
            gain=sum(people[p,2] for p in edge_people[ei] if not covered[p])/total
            # detour reduction upper bound: new dist via a-b
            # vectorized over peak pairs approx using D[:,a],D[:,b]
            # improvement for pair i,j: min(cur, D[i,a]+elen+D[j,b], D[i,b]+elen+D[j,a])
            Da=D[:,a]; Db=D[:,b]
            alt=np.minimum(Da[:,None]+elen[ei]+Db[None,:], Db[:,None]+elen[ei]+Da[None,:])
            cur=D[:,peak_ids]
            imp=np.maximum(0,cur-alt)/straight
            det_gain=np.triu(imp,1).sum()/(len(peaks)*(len(peaks)-1)/2)
            benefit=gain + (w_det*det_gain if cur_det>det_target else 0.2*det_gain)
            score=benefit/elen[ei]
            if best is None or score>best[0]: best=(score,ei,gain,det_gain)
        if best is None or best[0]<=0: break
        ei=best[1]; sel[ei]=True
        for p in edge_people[ei]:
            if not covered[p]: covered[p]=True; cov+=people[p,2]/total
    # prune redundant edges
    count=np.zeros(len(people),int)
    for ei in np.where(sel)[0]:
        for p in edge_people[ei]: count[p]+=1
    cov=people[count>0,2].sum()/total
    improved=True
    while improved:
        improved=False
        cand=[]
        for ei in np.where(sel)[0]:
            loss=sum(people[p,2] for p in edge_people[ei] if count[p]==1)/total
            cand.append((loss/elen[ei],ei,loss))
        cand.sort()
        for ratio,ei,loss in cand:
            if cov-loss < cov_target-0.005: continue
            sel[ei]=False
            bad,_=peak_bridge_len(nodes,edges,sel,peak_ids)
            # connectivity of selected nodes to peak0
            adj=[[] for _ in range(len(nodes))]
            for e2 in np.where(sel)[0]:
                a2,b2=edges[e2]; adj[a2].append(b2); adj[b2].append(a2)
            seen={peak_ids[0]}; stack=[peak_ids[0]]
            while stack:
                u=stack.pop()
                for v in adj[u]:
                    if v not in seen: seen.add(v); stack.append(v)
            disc=any(edges[e2][0] not in seen for e2 in np.where(sel)[0])
            if disc or bad/elen[sel].sum()>0.01 or detour(nodes,edges,sel,peak_ids)>1.36:
                sel[ei]=True; continue
            for p in edge_people[ei]: count[p]-=1
            cov-=loss; improved=True
    links=[list(edges[e]) for e in range(len(edges)) if sel[e]]
    net={"nodes":nodes.tolist(),"links":links,"peaks":peak_ids}; net["_len"]=float(elen[sel].sum()); net["_cov"]=float(cov); net["_det"]=float(detour(nodes,edges,sel,peak_ids)); return net


if __name__=="__main__":
    city=json.load(open(sys.argv[1]))
    best=None
    for seed in (1,2,3):
        net=build(city,seed=seed)
        ok=net["_cov"]>=0.748 and net["_det"]<=1.37
        key=(0 if ok else 1, net["_len"])
        if best is None or key<best[0]: best=(key,net)
    net=best[1]
    for kk in list(net):
        if kk.startswith("_"): del net[kk]
    json.dump(net,open(sys.argv[2],"w"))
