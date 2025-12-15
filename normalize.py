import pandas as pd
import os
import shutil
import sys
import tifffile as tiff
import cv2
import pickle
import numpy as np
from amath import *
import matplotlib.pyplot as plt
from scipy import cluster, spatial, interpolate
from sklearn import preprocessing
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from tqdm import tqdm

####################################################################################################################
#                                   Samples contours for for Equidistant Points 
####################################################################################################################

def sample_contour(contour, n_sample_pts=50):
    """
Interpolate give coordinates of an object contour using B-spline,
the fit 'n_sample_pts' equidistant points to the B-spline.

Parameters
------
contour:ndarray
x and y coordinates of object contour, with shape(2,n)
n_sample_pts : int
Number of sameple points after resample.

Return
--------
sampled_contour:ndarry
'n_sample_pts' equidistant contour sample points, with shape (2, n_sample_pts)
    """
    x,y=contour

    #check if object shape is closed
    if not (np.isclose(x[0], x[-1]) and np.isclose(y[0], y[-1])):
        x=np.append(x,x[0])
        y = np.append(y, y[0])

    distance = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    cum_distance = np.concatenate([[0], np.cumsum(distance)])

    sample_points=np.linspace(cum_distance[0], cum_distance[-1], n_sample_pts)
    #interpolate the data points using b-spline
    x_spliner=interpolate.splrep(cum_distance, x, s=0)
    y_spliner= interpolate.splrep(cum_distance, y, s=0)
    #fit points to b-spline
    x_samples=interpolate.splev(sample_points, x_spliner)
    y_samples=interpolate.splev(sample_points, y_spliner)
    sampled_contour = np.vstack([x_samples, y_samples])
    return sampled_contour

def sample_contours_dict_list(csv_file, save_path = './vampire_sampled_contour_data.pkl', n_points = 50):
    gene_sampled_dataframe_list = []
    contour_dataframe = pd.read_pickle(csv_file)
    for index, row in contour_dataframe.iterrows():
        name=row['name']
        x=row['contours_x']
        #print(row['contours_x'])
        #x = np.array([float(i) for i in row['contours_x'].split(' ')])
        y=row['contours_y']
        #print(row['contours_y'])
        #y = np.array([float(i) for i in row['contours_y'].split(' ')])
        
        contour = np.vstack([x, y])
        #print(contour)
        #print(contour.shape)
        contour = sample_contour(contour, n_sample_pts=n_points)
        contour_dict = {"name":name, "contours_x":contour[0], "contours_y":contour[1]}
        gene_sampled_dataframe_list.append(contour_dict)

    gene_sampled_dataframe=pd.DataFrame(gene_sampled_dataframe_list)
    gene_sampled_dataframe.to_pickle(save_path)

####################################################################################################################
#                                   Registers contours to get them in the same plane
####################################################################################################################

def register_contour(contour):
    #mean subtractd contour coordinates
    A=contour.T
    B, _= mean_center(A)
    #normlaize by characterstic length scale
    N=B.shape[0]
    R=np.sqrt(np.sum(B**2)/N)
    B_prime = B/R
    #principal component analysis
    V,T,d,_=pca(B_prime, method='svd')
    # let data point start at the right close to the major axis
    theta=np.arctan2(T[:,1], T[:,0])
    starting_index=np.argmin(np.abs(theta))
    reorder_index=np.hstack([
        np.arange(starting_index, N),
        np.arange(starting_index)
    ])
    T=T[reorder_index, :]
    theta=theta[reorder_index]
    #Make conotout positively oriented
    if theta[0]>theta[4]: # assume locally convex 4 is arbitary choice
        T=np.flip(T, axis=0)
    registered_contour=T.T
    return registered_contour



def register_contours_dict_list(pickle_file, gene_list, save_path = './negcon_selected_registered_contour_data.pkl'):
    concise_dataframe_list = []
    gene_registered_dataframe_list = []
    contour_dataframe = pd.read_pickle(pickle_file)
    for i in range(len(gene_list)):
        gene_dataframe = contour_dataframe[contour_dataframe['name']==gene_list[i]]
        if gene_list[i] == 'negcon':
            gene_dataframe_sample=gene_dataframe.sample(n=3000)
            concise_dataframe_list.append(gene_dataframe_sample)
            continue
        concise_dataframe_list.append(gene_dataframe)
    concise_df = pd.concat(concise_dataframe_list, ignore_index=True)
    for index, row in concise_df.iterrows():
        name=row['name']
        x=row['contours_x']
        y=row['contours_y']
        contour = np.vstack([x, y])
        contour = register_contour(contour)
        contour_dict = {"name":name, "contours_x":contour[0], "contours_y":contour[1]}
        gene_registered_dataframe_list.append(contour_dict)
    gene_registered_dataframe=pd.DataFrame(gene_registered_dataframe_list)
    gene_registered_dataframe.to_pickle(save_path)

    return gene_registered_dataframe

####################################################################################################################
#                                   Takes the mean of registered countours to align them
####################################################################################################################

def get_mean_registered_contour(registered_contours_pickle='./negcon_selected_registered_contour_data.pkl'):
    '''
    Computer mean of registered contours

    Parameters
    ---------
    registered_contours: list[ndarray]
    Registered contours, list with length n_contour, ndarray with shape (2, n_points).

    Returns
    ---------------
    men_registered_contour: ndarray
        Mean of registerd contours, with shape (2, n_Points)
    '''
    registered_contour_db = pd.read_pickle(registered_contours_pickle)
    all_x = np.array(registered_contour_db['contours_x'].tolist())
    all_y = np.array(registered_contour_db['contours_y'].tolist())

    mean_x=np.mean(all_x, axis=0)
    mean_y = np.mean(all_y, axis=0)
    registered_contour_db['mean_x']=[mean_x]*registered_contour_db.shape[0]
    registered_contour_db['mean_y']=[mean_y]*registered_contour_db.shape[0]
    registered_contour_db.to_pickle(registered_contours_pickle)
    return registered_contour_db

####################################################################################################################
#                                   Aligns contours to the mean
####################################################################################################################

def align_contour(contour, mean_contour):
    '''
    Returns aligned contours to thier mean.

    Parameters
    ------------------
    contours: list[ndarray]
        x and y coordinates of object contour, with shape(2,n).
    mean_contour: ndarray
        Mean contour coordinates of set of contours, with shape (2,n).

    Returns
    -----------------------
    aligned_contour ; ndarray
        Aligned contour closest to the mean contour with shape (2,n).
    see also
    ----------------------------
    vampire.amath.get_roation_matrix: Find roation matrix by Kabsch algorithm.
    Notes
    -----------------
    -- rubric:: **Defining the contours**
    Suppose we have :math:N' pairs or mean substracted :math:'x' and :math:'y'
    coordinates of the math:'i' the object contour stored in row vectors
    :math:'\mathbf{x}' and :math:'\mathbf{y}'.We define the coodinate matrix
    .. math::
        \math

    '''
    A = contour
    A_bar = mean_contour
    N=contour.shape[1]
    SSD_best = np.linalg.norm(A-A_bar)**2
    best_index = 0
    for i in range(N):
        starting_index=i
        reorder_index = np.hstack([
            np.arange(starting_index, N),
            np.arange(starting_index)]
        )
        A_i = A[:, reorder_index]
        R= get_rotation_matrix(A_i, A_bar)
        A_prime = R@A_i
        SSD_current = np.linalg.norm(A_prime - A_bar)**2
        if SSD_current < SSD_best:
            best_index=i
            SSD_best = SSD_current
    reorder_index = np.hstack([
        np.arange(best_index, N),
        np.arange(best_index)
    ])
    A_i = A[:, reorder_index]
    R = get_rotation_matrix(A_i, A_bar)
    A_prime = R@A_i
    aligned_contour = A_prime
    return aligned_contour

def align_contours(registered_contour_file = './negcon_selected_registered_contour_data.pkl', save_file = './negcon_selected_aligned_contours_pkl'):
    '''
    Returns aligned contours to their mean.

    Parameters
    -----------
    contours: list[ndarray]
        List of contour coordinates.List with length n_contours;
        ndarray with shape (2, n_points).
    mean_contour : ndaaray
        Mean of registered contours, with shape (n_contours, 2*n_points)

    '''
    registered_df = pd.read_pickle(registered_contour_file)
    gene_contours_list = []
    for index, row in registered_df.iterrows():   
        names=row['name']
        x = row['contours_x']
        y=row['contours_y']
        mean_x = row['mean_x']
        mean_y=row['mean_y']
        contour = np.vstack([x, y])
        mean_contour = np.vstack([mean_x, mean_y])      
        aligned_contour = align_contour(contour, mean_contour)
        gene_contours_list.append({'name':names, 'contour': aligned_contour.reshape(-1)})
    aligned_pd=pd.DataFrame(gene_contours_list)
    #print(aligned_pd.head())
    aligned_pd.to_pickle(save_file)
    return aligned_pd

def get_mean_aligned_contour(file = './negcon_selected_registered_contour_data.pkl'):
    '''
    compute mean of aligned contours.
    Parameters
    ---------------------
    aligned_contours_flat: ndarray
        Flattened aligned contours, with shape (n_contours, 2*n_points).

    returns
    -----------
    mean_contour_flat : ndarray
        Flattend mean contours, with size 2*n points
     '''
    
    aligned_contours_flat = np.asarray(aligned_contours_flat)
    mean_contour_flat = np.mean(aligned_contour_flat, axis=0)
    return mean_contour_flat    

def main():

    
    sample_contours_dict_list('vampire_contour_data.pkl')
    gene_list = ['CDC25A', 'LPAR1', 'PLK1', 'AURKB','negcon']# Edit the genes names as per your need
    registered_df=register_contours_dict_list('./vampire_sampled_contour_data.pkl', gene_list, save_path = './negcon_selected_registered_contour_data.pkl' )
    registered_df=get_mean_registered_contour('./negcon_selected_registered_contour_data.pkl')
    aligned_contours = align_contours(registered_contour_file = './negcon_selected_registered_contour_data.pkl', save_file = './negcon_selected_aligned_contours_pkl')

if __name__=="__main__":
    main()
