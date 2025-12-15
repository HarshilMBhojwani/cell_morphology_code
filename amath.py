import numpy as np

def mean_center(A):
    A_bar=np.mean(A, axis=0)

    B=A-A_bar
    return B, A_bar


def pca(A, method=None):
    if method is None:
        m,n=A.shape
        if m>=n:
            return _pca_eig(A)
        else:
            return _pca_svd(A)
    elif method == 'eig':
        return _pca_eig(A)
    elif method =='svd':
        return _pca_svd(A)
    else:
        raise ValueError(f"Unrecognized method {method}.\n"
            f"Expected method from one {'svd', 'eig'}")


def _pca_eig(A):
    B, mean=mean_center(A)
    c=B.T@B/(B.shape[0]-1)
    d,V=np.linalg.eigh(c) #d is diagonal entries of d
    #sort the eigenvalues and eigenvectors in descending order
    # the convention of 'eigh()' gives them in ascending order
    sorting_index=np.arange(len(d))[::-1]
    d=d[sorting_index]
    V=V[:, sorting_index]

    #V_2=V[:, :2]
    #T_2=B@V_2

    T=B@V
    #return V_2, T_2, d
    return V, T, d, mean



def _pca_svd(A):
    n=len(A)
    B, mean=mean_center(A)
    U, s, VT=np.linalg.svd(B, full_matrices=False)
    V=VT.T
    T=U@np.diag(s)
    d=s**2/(n-1)

    return V,T,d, mean


def get_rotation_matrix(A,B):
    C=A@B.T
    U,s,VT=np.linalg.svd(C)
    V=VT.T
    R=V@U.T
    return R
