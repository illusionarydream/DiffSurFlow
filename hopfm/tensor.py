import taichi as ti

@ti.dataclass
class Tensor2:
    m0: ti.math.mat2
    m1: ti.math.mat2

dim=2
real=float

@ti.func
def mul_tm(T, M): # tensor @ matrix
    result=Tensor2()
    t=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                for m in ti.static(range(dim)):
                    _result[i][j,k]+=t[i][j,m]*M[m,k]

    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def mul_t_imk_m_mj(T, M): # tensor @ matrix
    result=Tensor2()
    t=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                for m in ti.static(range(dim)):
                    _result[i][j,k]+=t[i][m,k]*M[m,j]

    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def mul_mt(M, T):
    result=Tensor2()
    t=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                for m in ti.static(range(dim)):
                    _result[i][j,k]+=M[i,m]*t[m][j,k]

    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def mul_tv(T, V):
    result=Tensor2()
    t=[T.m0, T.m1]
    _result=ti.Matrix.zero(n=dim,m=dim,dt=real)

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for m in ti.static(range(dim)):
                _result[i,j]+=t[i][j,m]*V[m]
    return _result

@ti.func
def mul_t_ikj_v_k(T, V):
    result=Tensor2()
    t=[T.m0, T.m1]
    _result=ti.Matrix.zero(n=dim,m=dim,dt=real)

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for m in ti.static(range(dim)):
                _result[i,j]+=t[i][m,j]*V[m]
    return _result

@ti.func
def mul_vt(V, T):
    result=Tensor2()
    t=[T.m0, T.m1]
    _result=ti.Matrix.zero(n=dim,m=dim,dt=real)

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for m in ti.static(range(dim)):
                _result[i,j]+=V[m]*t[m][i,j]

    return _result

@ti.func
def matk2tensor(M0,M1):
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]
    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            _result[i][j,0]=M0[i,j]
            _result[i][j,1]=M1[i,j]
    
    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def add_tt(T0,T1):
    _T0=[T0.m0, T0.m1]
    _T1=[T1.m0, T1.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]
    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                _result[i][j,k]=_T0[i][j,k]+_T1[i][j,k]

    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def minus_tt(T0,T1):
    _T0=[T0.m0, T0.m1]
    _T1=[T1.m0, T1.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]
    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                _result[i][j,k]=_T0[i][j,k]-_T1[i][j,k]

    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def transpose_t(T):
    _T=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]
    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                _result[i][j,k]=_T[k][j,i]

    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def mul_ts(T,s):
    _T=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]
    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                _result[i][j,k]=_T[i][j,k]*s
    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def mul_t_ijk_v_kk(T,V):
    
    _T=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                for m in ti.static(range(dim)):
                    _result[i][j,k]+=_T[i][j,m]*V[m]*V[k]
    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def mul_t_ijk_v_jj(T,V):
    
    _T=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                for m in ti.static(range(dim)):
                    _result[i][j,k]+=_T[i][m,k]*V[m]*V[j]
    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def tensor_kij_ijk(T):
    
    _T=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                _result[i][j,k]=_T[k][i,j]
    return Tensor2(m0=_result[0],m1=_result[1])

@ti.func
def tensor_ikj_ijk(T):
    
    _T=[T.m0, T.m1]
    _result=[ti.Matrix.zero(n=dim,m=dim,dt=real), ti.Matrix.zero(n=dim,m=dim,dt=real)]

    for i in ti.static(range(dim)):
        for j in ti.static(range(dim)):
            for k in ti.static(range(dim)):
                _result[i][j,k]=_T[i][k,j]
    return Tensor2(m0=_result[0],m1=_result[1])