# SPDX-License-Identifier: MPL-2.0
"""Exercise the backend ABI directly, including paths not used by ATen."""
import ctypes as C
import torch

api=C.CDLL(None)
ptr=C.c_void_p
i64=C.c_int64
i32=C.c_int
handle=ptr()
live=[]
def checked(rc):
    if rc:
        message=C.create_string_buffer(512)
        api.cudnnGetLastErrorString(message,C.c_size_t(512))
        raise RuntimeError(rc,message.value)
def create(kind):
    d=ptr()
    checked(api.cudnnBackendCreateDescriptor(kind,C.byref(d)))
    live.append(d)
    return d
def release(keep=None):
    for d in live[::-1]:
        if d is not keep:
            checked(api.cudnnBackendDestroyDescriptor(d))
            live.remove(d)
def put(d,key,t,*values):
    ty={0:ptr,2:C.c_bool,3:i64,4:C.c_float,6:ptr,15:ptr}.get(t,i32)
    buf=(ty*len(values))(*values)
    checked(api.cudnnBackendSetAttribute(d,key,t,i64(len(values)),buf))
def desc(kind,*attrs):
    d=create(kind)
    for attr in attrs:put(d,*attr)
    checked(api.cudnnBackendFinalize(d))
    return d
def tensor(uid,shape,temp=False):
    return desc(17,(901,1,0),(906,3,uid),(900,3,16),(902,3,*shape),
                (903,3,*torch.empty(shape,device='meta').stride()),(907,2,temp))
def graph(ops):
    g=desc(15,(800,0,handle),(801,15,*ops))
    heur=desc(4,(200,8,0),(201,15,g))
    cfg=create(3)
    count=i64()
    checked(api.cudnnBackendGetAttribute(heur,202,15,i64(1),C.byref(count),C.byref(cfg)))
    assert count.value==1
    plan=desc(5,(400,0,handle),(401,15,cfg))
    size=i64()
    checked(api.cudnnBackendGetAttribute(plan,402,3,i64(1),C.byref(count),C.byref(size)))
    engine=create(2)
    checked(api.cudnnBackendGetAttribute(cfg,300,15,i64(1),C.byref(count),C.byref(engine)))
    index=i64(-1)
    checked(api.cudnnBackendGetAttribute(engine,1301,3,i64(1),C.byref(count),C.byref(index)))
    assert index.value==0
    release(plan)
    return plan,torch.empty(size.value,device='cuda',dtype=torch.uint8)
def execute(plan,workspace,bindings,expect_error=False):
    pack=desc(16,(1000,3,*bindings),(1001,6,*(v.data_ptr() for v in bindings.values())),
              (1003,6,workspace.data_ptr()))
    rc=api.cudnnBackendExecute(handle,plan,pack)
    if expect_error: assert rc==2000,rc
    else: checked(rc)
    release(plan)
def pw(mode,x,y,b=None):
    p=desc(0,(0,14,mode),(1,1,0))
    args=[(750,15,p),(751,15,x),(753,15,y)]
    if b:args.append((752,15,b))
    return desc(13,*args)
def compare(label,out,ref):
    got=out.cpu()
    print(label,'max_abs',(got-ref).abs().max().item())
    torch.testing.assert_close(got,ref,rtol=2e-4,atol=2e-5)

def chain():
    shape=(2,8,16,16)
    x=tensor(1,shape)
    w=tensor(2,(8,8,3,3))
    bias=tensor(3,(1,8,1,1))
    hidden=tensor(11,shape,True)
    shifted=tensor(12,shape,True)
    out=tensor(4,shape)
    conv=desc(1,(100,1,0),(101,7,1),(106,3,2),(102,3,1,1),(103,3,1,1),(104,3,1,1),(105,3,1,1))
    op=desc(10,(702,15,conv),(703,15,w),(704,15,x),(705,15,hidden))
    # Deliberately reverse dependency order and destroy temporary descriptors.
    plan,workspace=graph([pw(100,shifted,out),pw(0,hidden,shifted,bias),op])
    assert workspace.numel()>=2*torch.empty(shape).numel()*4
    for _ in range(2):
        a=torch.randn(shape)
        weight=torch.randn(8,8,3,3)*.05
        b=torch.randn(1,8,1,1)
        result=torch.empty(shape,device='cuda')
        values={4:result,2:weight.cuda(),3:b.cuda(),1:a.cuda()}
        execute(plan,workspace,{k:v for k,v in values.items() if k!=3},True)
        execute(plan,workspace,values)
        compare('conv+bias+relu',result,(torch.nn.functional.conv2d(a,weight,padding=1)+b).relu())
    release()

def dense():
    a,b=torch.randn(2,5,7),torch.randn(2,7,6)
    x,w=tensor(1,a.shape),tensor(2,b.shape)
    z=tensor(3,(2,5,6),True)
    y=tensor(4,(2,5,1))
    mm=desc(19,(1520,15,x),(1521,15,w),(1522,15,z),(1523,15,desc(18,(1500,1,0))))
    red=desc(22,(1610,15,z),(1611,15,y),(1612,15,desc(21,(1600,18,0),(1601,1,0))))
    plan,workspace=graph([mm,red])
    out=torch.empty(2,5,1,device='cuda')
    execute(plan,workspace,{2:b.cuda(),1:a.cuda(),4:out})
    compare('batched matmul+sum',out,(a@b).sum(-1,keepdim=True))
    release()

def concatenate():
    a,b=torch.randn(2,3,4),torch.randn(2,2,4)
    x,w=tensor(1,a.shape),tensor(2,b.shape)
    h,y=tensor(3,(2,5,4),True),tensor(4,(2,20))
    op=desc(27,(1800,3,1),(1801,15,x,w),(1803,15,h))
    plan,workspace=graph([op,desc(31,(2200,15,h),(2201,15,y))])
    out=torch.empty(2,20,device='cuda')
    execute(plan,workspace,{1:a.cuda(),2:b.cuda(),4:out})
    compare('concat+reshape',out,torch.cat([a,b],1).reshape(2,20))
    release()

def pool():
    for mode in [3,2,4]:
        a=torch.randn(2,4,8,8,requires_grad=True)
        y=(torch.nn.functional.max_pool2d(a,2) if mode==3 else torch.nn.functional.avg_pool2d(a,2,count_include_pad=mode==2))
        g=torch.randn_like(y)
        grad=torch.autograd.grad(y,a,g)[0]
        x,z,dy,dx=[tensor(i,t.shape) for i,t in enumerate([a,y,g,grad],1)]
        p=desc(24,(1700,21,mode),(1701,1,0),(1702,3,2),(1703,3,0,0),(1704,3,0,0),(1705,3,2,2),(1706,3,2,2))
        f=desc(25,(1710,15,x),(1711,15,z),(1716,15,p))
        b=desc(26,(1720,15,dx),(1721,15,dy),(1725,15,p),(1726,15,x),(1727,15,z))
        plan,workspace=graph([b,f])
        bufs={1:a.detach().cuda(),2:torch.empty_like(y,device='cuda'),3:g.cuda(),4:torch.empty_like(a,device='cuda')}
        execute(plan,workspace,bufs)
        compare('pool '+str(mode),bufs[2],y.detach())
        compare('pool dx '+str(mode),bufs[4],grad)
        release()

def stats():
    a=torch.randn(2,4,8,8)
    dims=(1,4,1,1)
    op=desc(14,(770,16,0),(771,1,0),(772,15,tensor(1,a.shape)),(773,15,tensor(2,dims)),(774,15,tensor(3,dims)))
    plan,workspace=graph([op])
    bufs={1:a.cuda(),2:torch.empty(dims,device='cuda'),3:torch.empty(dims,device='cuda')}
    execute(plan,workspace,bufs)
    compare('stats sum',bufs[2],a.sum((0,2,3),keepdim=True))
    compare('stats squares',bufs[3],a.square().sum((0,2,3),keepdim=True))
    release()

def norm():
    a=torch.randn(2,4,8,8,requires_grad=True)
    s=torch.randn(4,requires_grad=True)
    bias=torch.randn(4,requires_grad=True)
    g=torch.randn_like(a)
    eps=torch.tensor([1e-5],dtype=torch.float64)
    y=torch.nn.functional.batch_norm(a,None,None,s,bias,training=True)
    grads=torch.autograd.grad(y,(a,s,bias),g)
    x,o,dy,dx=[tensor(i,a.shape) for i in [1,2,3,4]]
    scale,b,ds,db,mean,inv=[tensor(i,(1,4,1,1)) for i in range(5,11)]
    e=desc(17,(901,1,1),(906,3,11),(900,3,8),(902,3,1),(903,3,1),(908,2,True))
    f=desc(29,(2000,27,2),(2001,28,1),(2002,15,x),(2003,15,mean),(2004,15,inv),
           (2005,15,scale),(2006,15,b),(2007,15,e),(2013,15,o))
    back=desc(30,(2100,27,2),(2101,15,x),(2102,15,mean),(2103,15,inv),(2104,15,dy),
              (2105,15,scale),(2106,15,e),(2107,15,ds),(2108,15,db),(2109,15,dx))
    plan,workspace=graph([back,f])
    bufs={1:a.detach().cuda(),2:torch.empty_like(a,device='cuda'),3:g.cuda(),4:torch.empty_like(a,device='cuda'),
          5:s.detach().cuda(),6:bias.detach().cuda(),11:eps}
    bufs.update({k:torch.empty(4,device='cuda') for k in range(7,11)})
    execute(plan,workspace,bufs)
    compare('bn y',bufs[2],y.detach())
    for i,v in zip((4,7,8),grads):compare('bn grad '+str(i),bufs[i],v)
    compare('bn mean',bufs[9],a.detach().mean((0,2,3)))
    compare('bn invstd',bufs[10],(a.detach().var((0,2,3),unbiased=False)+1e-5).rsqrt())
    release()

def activations():
    for mode,fn in [(100,torch.relu),(101,torch.tanh),(102,torch.sigmoid),(103,torch.nn.functional.elu)]:
        a=torch.randn(2,4,8,8,requires_grad=True)
        grad=torch.randn_like(a)
        x,y,dy,dx=[tensor(i,a.shape) for i in range(1,5)]
        back=desc(13,(750,15,desc(0,(0,14,mode+100),(1,1,0))),(751,15,x),(756,15,dx),(757,15,dy))
        plan,workspace=graph([pw(mode,x,y),back])
        bufs={1:a.detach().cuda(),2:torch.empty_like(a,device='cuda'),3:grad.cuda(),4:torch.empty_like(a,device='cuda')}
        execute(plan,workspace,bufs)
        compare('activation '+str(mode),bufs[2],fn(a).detach())
        compare('activation dx '+str(mode),bufs[4],torch.autograd.grad(fn(a),a,grad)[0])
        release()

def low_mm():
    for dtype,code in [(torch.float16,2),(torch.bfloat16,9)]:
        a,b=torch.randn(2,8,16).to(dtype),torch.randn(2,16,8).to(dtype)
        def mat(i,s):
            return desc(17,(901,1,code),(906,3,i),(900,3,16),(902,3,*s),(903,3,*torch.empty(s,device='meta').stride()))
        op=desc(19,(1520,15,mat(1,a.shape)),(1521,15,mat(2,b.shape)),(1522,15,mat(3,(2,8,8))),(1523,15,desc(18,(1500,1,0))))
        plan,workspace=graph([op])
        out=torch.empty(2,8,8,device='cuda',dtype=dtype)
        execute(plan,workspace,{1:a.cuda(),2:b.cuda(),3:out})
        ref=a.float()@b.float()
        rel=(out.cpu().float()-ref).norm()/ref.norm()
        print('matmul',dtype,rel.item())
        assert rel < (.002 if code==2 else .01)
        release()

def rng():
    for mode in (1,2):
        op=desc(33,(2310,15,tensor(1,(65536,))),(2311,3,182),(2312,15,desc(32,(2300,29,mode))))
        plan,workspace=graph([op])
        x=torch.empty(65536,device='cuda')
        execute(plan,workspace,{1:x})
        first=x.cpu()
        execute(plan,workspace,{1:x})
        assert torch.equal(first,x.cpu())
        print('rng',mode,first.mean().item(),first.std().item())
        assert abs(first.mean().item()-(.5 if mode==1 else 0))<.02
        assert abs(first.std().item()-(.288675 if mode==1 else 1))<.02
        if mode==1:assert first.min()>=0 and first.max()<=1
        release()

def split_bn():
    a=torch.randn(2,4,8,8,requires_grad=True)
    scale=torch.randn(4,requires_grad=True)
    bias=torch.randn(4,requires_grad=True)
    g=torch.randn_like(a)
    y=torch.nn.functional.batch_norm(a,None,None,scale,bias,training=True)
    dx,ds,db=torch.autograd.grad(y,(a,scale,bias),g)
    def scalar(uid,dt):
        return desc(17,(901,1,dt),(906,3,uid),(900,3,8),(902,3,1),(903,3,1),(908,2,True))
    t={i:tensor(i,(1,4,1,1)) for i in range(3,16)}
    t[1],t[2]=tensor(1,a.shape),tensor(2,a.shape)
    t[16],t[17],t[18]=scalar(16,10),scalar(17,1),scalar(18,1)
    for i in range(19,23):t[i]=tensor(i,(1,4,1,1))
    stat=desc(14,(770,16,0),(771,1,0),(772,15,t[1]),(773,15,t[3]),(774,15,t[4]))
    # sum, square sum, gamma, beta, old/new running stats, saved stats,
    # equivalent scale/bias, sample count, epsilon, averaging factor
    ids=(3,4,5,6,19,20,21,22,7,8,9,10,16,17,18)
    fin=desc(20,(780,17,0),(781,1,0),*((k,15,t[i]) for k,i in enumerate(ids,782)))
    ids=(7,8,5,1,2,11,12,13,14,15)
    bw=desc(23,(1620,1,0),*((k,15,t[i]) for k,i in enumerate(ids,1621)))
    plan,workspace=graph([bw,fin,stat])
    buf={i:torch.empty(4,device='cuda') for i in range(3,23)}
    buf.update({1:a.detach().cuda(),2:g.cuda(),5:scale.detach().cuda(),6:bias.detach().cuda(),
                16:torch.tensor(128),17:torch.tensor(1e-5,dtype=torch.double),18:torch.tensor(.1,dtype=torch.double),
                19:torch.zeros(4).cuda(),20:torch.ones(4).cuda()})
    execute(plan,workspace,buf)
    v=lambda i:buf[i].cpu().view(1,-1,1,1)
    compare('finalize y',v(9)*a.detach()+v(10),y.detach())
    compare('running mean',buf[21],a.detach().mean((0,2,3))*.1)
    compare('running var',buf[22],a.detach().var((0,2,3))*.1+.9)
    compare('split dx',v(13)*g+v(14)*a.detach()+v(15),dx)
    compare('split ds',buf[11],ds)
    compare('split db',buf[12],db)
    release()

def signal():
    src=torch.randn(16).cuda()
    flag=torch.zeros(1,dtype=torch.int32,device='cuda')
    dst=torch.empty_like(src)
    for mode in (0,1):
        f=desc(17,(901,1,4),(906,3,2),(900,3,4),(902,3,1),(903,3,1))
        op=desc(28,(1900,25,mode),(1901,15,f),(1902,3,17),(1903,15,tensor(1,(16,))),(1904,15,tensor(3,(16,))))
        plan,workspace=graph([op])
        execute(plan,workspace,{1:src,2:flag,3:dst})
        assert flag.cpu().item()==17 and torch.equal(dst.cpu(),src.cpu())
        release()
    print('signal PASS')

def metadata():
    # cuDNN 9.1.0 enumerates kinds 0..33. Exercise each descriptor's lifecycle.
    for kind in range(34):
        d=create(kind)
        checked(api.cudnnBackendInitialize(d))
    release()
    for kind,attrs in [
        (6,[(500,3,70),(501,3,4096),(502,3,1,2),(503,13,902)]),
        (7,[(600,9,1),(601,3,1)]),
        (8,[(1200,9,1),(1201,3,4),(1202,3,0),(1203,3,1)]),
        (9,[(1100,3,70),(1101,12,0)])]:
        obj=desc(kind,*attrs)
        for key,t,*values in attrs:
            array=((i64 if t==3 else i32)*len(values))()
            count=i64()
            checked(api.cudnnBackendGetAttribute(obj,key,t,i64(len(values)),C.byref(count),array))
            assert count.value==len(values) and list(array)==values
    e=tensor(18,(2,4,5,6))
    assert api.cudnnBackendSetAttribute(e,906,3,i64(1),C.byref(i64(2)))==2000
    release()
    print('descriptor lifecycle 34/34 metadata PASS')

def negative():
    t=tensor(1,(2,3))
    checked(api.cudnnBackendInitialize(t))
    assert api.cudnnBackendFinalize(t)==2000
    x,y=tensor(2,(2,3)),tensor(3,(2,3),True)
    try: graph([pw(100,x,y),pw(100,y,x)])
    except RuntimeError as e: assert e.args[0]==2000
    else: raise AssertionError('cycle accepted')
    release()
    print('negative PASS')
torch.manual_seed(42)
checked(api.cudnnCreate(C.byref(handle)))
try:
    metadata()
    negative()
    split_bn()
    signal()
    chain()
    dense()
    concatenate()
    pool()
    stats()
    norm()
    low_mm()
    activations()
    rng()
    print('dag PASS')
finally:
    release()
    checked(api.cudnnDestroy(handle))
